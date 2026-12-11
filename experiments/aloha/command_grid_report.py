"""Report CliffStop calibration with leave-one-episode-out placement choice."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from cliffstop import select_schedule
from cliffstop_replay import AlohaKinematics,search_space
from command_stats import read,dist_matrix,metric,episode_summary,json_save

PLACEMENTS=sorted(search_space({4}))


def scene(x,fk):
    d={}
    dist=dist_matrix(fk,x['actions'])
    for m in ('raw','canonical'):
        get=lambda s:x[m+'_'+s]
        ref=get('native')
        i=ref.argmax()
        redraw=np.array([get(f'redraw_{k}').argmax() for k in range(8)])
        noise=dist[i,redraw].mean()
        fine=dist[i,get('fine').argmax()]
        threshold=max(noise,fine)
        d.update({m+'/noise_mm':noise,m+'/fine_mm':fine,m+'/tol_mm':threshold,
                  m+'/tol_zero':float(threshold==0),m+'/uniform_exceed':float((dist[i]>threshold).mean())})
        assert np.array_equal(get('cap_111'),get('grid_0_0_0'))
        for name in ['cap_111','cap_112','cap_121',*PLACEMENTS]:
            key=m+'/'+name
            v=get(name)
            metric(d,key,v,ref,dist)
            j=v.argmax()
            d[key+'/exceed']=float(dist[i,j]>threshold)
            d[key+'/equal_switch']=float(dist[i,j]==threshold and i!=j)
    for a in ('native','cap_111'):
        metric(d,'swap_vs_raw/'+a,x['swap_'+a],x['raw_'+a],dist)
        metric(d,'canonical_vs_raw/'+a,x['canonical_'+a],x['raw_'+a],dist)
    metric(d,'swap/short_vs_native',x['swap_cap_111'],x['swap_native'],dist)
    return d


def select(rows,m):
    names=['cap_111']+PLACEMENTS
    a=np.array([[d[m+'/'+k+'/exceed'] for k in names] for _,_,d in rows])
    rate=a.mean(0)
    r=select_schedule({(3 if j==0 else 4,k):p for j,(k,p) in enumerate(zip(names,rate))},.10,.05)
    r['tied_best_four']=[names[i+1] for i,p in enumerate(rate[1:]) if p==rate[1:].min()]
    k=int(np.argmin(rate[1:]))+1
    r['locked_four']=names[k]
    if len(rows)>1:
        loo=1+np.argmin(a[:,1:].sum(0)[None]-a[:,1:],axis=1)
        r['heldout_four_exceed']=float(a[np.arange(len(a)),loo].mean())
        r['loo_frequency']=dict(Counter(names[i] for i in loo))
    return r


def report(root,partial=False):
    cfg=json.loads((root/'manifest.json').read_text())
    fk=AlohaKinematics(Path(cfg['robot_xml']))
    data=[]
    for p in sorted((root/'rows').glob('*.npz')):
        x=read(p)
        ep,t,*_=x['meta']['job']
        data.append((t,ep,scene(x,fk)))
    assert data and (partial or len(data)==len(cfg['jobs']))
    summary=episode_summary(data,200 if partial else 3000)
    return dict(n=len(data),partial=partial,selection={m:select(data,m) for m in ('raw','canonical')},summary=summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    r=report(args.root,args.partial)
    json_save(args.root/('partial.json' if args.partial else 'summary.json'),r)
    print(r['n'],r['selection'])
