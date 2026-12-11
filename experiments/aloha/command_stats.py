"""Per-scene metrics and paired, instruction-stratified episode bootstrap."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

PAIR=np.triu_indices(8,1)


def read(path):
    with np.load(path,allow_pickle=False) as data:
        out=dict(data)
    out['meta']=json.loads(str(out['meta']))
    return out


def aggregate(raw):
    v=np.asarray(raw,dtype=float)
    hit=v>float(np.float32(.05))
    return np.where(hit.sum(-1)*2>=v.shape[-1],(hit*v).sum(-1)/np.maximum(hit.sum(-1),1),0)


def center(x):return x-x.mean(-1,keepdims=True)
def rms(x):return np.sqrt((np.asarray(x,dtype=float)**2).mean())


def ranking(x,y,dist=None):
    x,y=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float))
    assert x.shape[-1]==8
    i,j=PAIR
    g=y[...,i]-y[...,j]
    h=x[...,i]-x[...,j]
    hit=.5+.5*np.sign(g)*np.sign(h)
    w=np.abs(g)
    p=x.argmax(-1)
    q=y.argmax(-1)
    loss=y.max(-1)-np.take_along_axis(y,p[...,None],axis=-1)[...,0]
    span=np.ptp(y,axis=-1)
    unique=(y==y.max(-1,keepdims=True)).sum(-1)==1
    ret={'top1':float((p==q).mean()),'regret':float(loss.mean()),
         'ref_unique':float(unique.mean()),'ties':float(((x==x.max(-1,keepdims=True)).sum(-1)>1).mean())}
    if unique.any():ret['unique_top1']=float((p==q)[unique].mean())
    if w.sum()>0:
        ret.update(pair=float(hit[w>0].mean()),weighted=float((hit*w).sum()/w.sum()),
                   regret_fraction=float((loss[span>0]/span[span>0]).mean()))
    if dist is not None:ret['mm']=float(dist[p,q].mean())
    return ret


def metric(d,key,x,y,dist=None):
    d.update({key+'/'+k:v for k,v in ranking(x,y,dist).items()})


def compare(d,name,left,right):
    for k in ('pair','top1','unique_top1','weighted','regret','mm','regret_fraction'):
        if left+'/'+k in d and right+'/'+k in d:
            d[name+'/'+k]=d[left+'/'+k]-d[right+'/'+k]


def dist_matrix(fk,acts):
    x=fk(acts)
    return np.linalg.norm(x[:,None]-x[None,:],axis=-1).mean((-1,-2))


def episode_summary(rows,draws=3000):
    # rows are (instruction, episode, metrics). Multiple pools are averaged
    # inside the episode. Every metric uses its own finite eligible denominator.
    assert rows
    keys=sorted(set().union(*(d.keys() for _,_,d in rows)))
    groups={}
    for t,e,d in rows:groups.setdefault((t,e),[]).append([d.get(k,np.nan) for k in keys])
    def mean(a):
        n=np.isfinite(a).sum(axis=0)
        return np.divide(np.nansum(a,axis=0),n,out=np.full(len(keys),np.nan),where=n>0)
    ids=sorted(groups)
    grid=np.stack([mean(np.asarray(groups[g])) for g in ids])
    tasks=sorted(set(t for t,e in ids))
    tids=np.array([t for t,e in ids])
    by={t:mean(grid[tids==t]) for t in tasks}
    assert not np.isinf(grid).any()
    rng=np.random.default_rng(5813)
    weights=np.zeros((draws,len(ids)))
    for t in tasks:
        ix=np.where(tids==t)[0]
        weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=draws)
    out={}
    for start in range(0,len(keys),128):
        block=grid[:,start:start+128]
        counts=weights@np.isfinite(block)
        boot=np.divide(weights@np.nan_to_num(block),counts,out=np.full_like(counts,np.nan),where=counts>0)
        ci=np.nanquantile(boot,[.025,.975],axis=0)
        for j,k in enumerate(keys[start:start+128]):
            x=block[:,j];x=x[np.isfinite(x)]
            sub={t:float(v[start+j]) for t,v in by.items() if np.isfinite(v[start+j])}
            out[k]=dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),ci95=ci[:,j].tolist(),
                        macro=float(np.mean(list(sub.values()))),by_instruction=sub)
    return out


def json_save(p,output):
    tmp=p.with_suffix('.saving')
    tmp.write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(p)
