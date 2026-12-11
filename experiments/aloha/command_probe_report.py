"""Select at most one single-query probe per reference using the first ten development episodes."""
import argparse
import json
from pathlib import Path
import numpy as np
from command_stats import read,aggregate,metric,compare,episode_summary,json_save


def scores(x):
    methods={name:aggregate(z[...,None]) for name,z in x.items() if ':' in name}
    for base in ('raw','canonical','mean'):
        for layer in ('action','future'):
            key=f'{base}:{layer}:'
            if key+'-4' in x:
                methods[key+'symmetric']=(x[key+'4']-x[key+'-4'])/8
        if 'raw:action:0' in x and base=='raw':
            methods['raw:action:subtract']=x['raw:future:1']-x['raw:action:0']
    return methods


def scene(x,m):
    assert x['meta']['job']==m['meta']['job'] and np.array_equal(x['actions'],m['actions'])
    d={'radius':float(x['radius'])}
    methods=scores(x)
    for bg in ('raw','canonical','mean'):
        assert np.array_equal(x[f'{bg}:future:1'],m[f'values_{bg}'][:,:,0,0,0])
    for ref in ('raw','donor'):
        truth=m['reference_'+ref].mean(0)
        for name,z in methods.items():metric(d,f'{ref}/{name}',z,truth)
        for name,z in methods.items():
            bg=name.split(':')[0]
            compare(d,f'gain/{ref}/{name}',f'{ref}/{name}',f'{ref}/{bg}:future:1')
            compare(d,f'vs_tile/{ref}/{name}',f'{ref}/{name}',f'{ref}/canonical:future:1')
    return d


def report(root,mat,partial=False):
    c=json.loads((root/'manifest.json').read_text())
    sel=c['selection']
    rows={}
    for p in sorted((root/'rows').glob('*.npz')):
        q=mat/'rows'/p.name
        if partial and not q.exists():continue
        x,m=read(p),read(q)
        ep,t=x['meta']['job'][:2]
        rows[x['meta']['idx']]=(t,ep,scene(x,m))
    assert rows and (partial or len(rows)==len(c['jobs']))
    ret={'n':len(rows),'partial':partial}
    for group,order in [('explore',sel['explore']),('check',sel['check']),('all',range(20))]:
        cohort=[rows[j] for j in order if j in rows]
        if not cohort:continue
        ret[group]=episode_summary(cohort,200 if partial else 3000)
    choose={}
    for ref in ('raw','donor'):
        names=sorted(f'{bg}:{stage}:{f}' for bg in sel['target_'+ref] for stage in sel['allowed_stages'] for f in sel['factors'])
        cheap=sorted(f'{bg}:future:1' for bg in sel['target_'+ref])
        s=ret['explore']
        get=lambda name:s[f'{ref}/{name}/pair']['mean']
        name=max(names,key=get);control=max(cheap,key=get)
        out={'name':name,'simple':control,'score_explore':get(name),'best_simple_explore':get(control)}
        if 'check' in ret:
            s=ret['check']
            out.update(score_check=get(name),simple_check=get(control))
        choose[ref]=out
    ret['choices']=choose
    return ret


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('matrix',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    ret=report(a.root,a.matrix,a.partial)
    json_save(a.root/('partial.json' if a.partial else 'summary.json'),ret)
    print(ret['n'],ret['choices'])
