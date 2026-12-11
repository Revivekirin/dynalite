"""Audit transfer of the schedule selected with naive tiling to exact tiling."""
import numpy as np
from command_matrix import build,paired
from command_grid import seeds
def run(study,item,job,config,data,progress):
    base=job[4]
    acts,mods,meta=build(study,item,base,0)
    fs,vs=seeds(base,10)
    out={'actions':meta['actions']}
    for i in range(8):
        _,s,_,other=paired(study,mods['canonical',i],fs,vs,config['placements'])
        for name,v in dict(native=s[0],cap_111=s[1],**other).items():
            out.setdefault(name,[]).append(v)
    return out

if __name__=='__main__':
    from command_stats import read,episode_summary,json_save,metric
    from pathlib import Path
    import sys,json
    root,grid=map(Path,sys.argv[1:3])
    rows=[]
    for p in sorted((root/'rows').glob('*.npz')):
        x=read(p);y=read(grid/'rows'/p.name)
        assert x['meta']['job']==y['meta']['job'] and np.array_equal(x['actions'],y['actions'])
        d={}
        for k in x:
            if k in ('meta','actions'):continue
            a=x[k];b=y['canonical_'+k]
            metric(d,k,a,b)
            d[k+'/max_difference']=float(np.abs(a-b).max())
            d[k+'/parity']=float(np.array_equal(a,b))
        ep,t=x['meta']['job'][:2]
        rows.append((t,ep,d))
    assert len(rows)==20
    json_save(root/'summary.json',dict(n=len(rows),partial=False,summary=episode_summary(rows)))
