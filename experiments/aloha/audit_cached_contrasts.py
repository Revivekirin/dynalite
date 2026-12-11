"""Exploratory analysis of the previously exposed two-block ranking panel."""
import argparse
import json
from pathlib import Path
import numpy as np
from summarize_slots import load


def center(x):
    return x - x.mean(-1,keepdims=True)


def observation(row):
    c = [sorted(b["candidates"],key=lambda c:c["candidate"]) for b in row["blocks"]]
    assert len(c)==2 and all([x['candidate'] for x in b] == list(range(8)) for b in c)
    s = lambda method: np.array([[x['scores'][method]['score'] for x in b] for b in c])
    f, h = s('full'), s('shallow')
    df = center(f-h)
    cf = center(f)
    p,q=f.argmax(-1),h.argmax(-1)
    d={'full_contrast_power': (cf**2).mean(),
       'full_repeatable': (cf[0]*cf[1]).mean(),
       'delta_contrast_power': (df**2).mean(),
       'delta_repeatable': (df[0]*df[1]).mean(),
       'delta_uncentered_power': ((f-h)**2).mean(),
       'delta_offset_power': ((f-h).mean(-1)**2).mean(),
       'same_block_full_advantage': (f[np.arange(2),p]-f[np.arange(2),q]).mean(),
       'other_block_full_advantage': (f[np.arange(2),p[::-1]]-f[np.arange(2),q[::-1]]).mean(),
       'other_block_full_gain_over_random': (f[np.arange(2),p[::-1]]-f.mean(-1)).mean(),
       'flip': (p!=q).mean(), 'two_block_full_flip':float(p[0]!=p[1]),
       'full_flat':(np.ptp(f,axis=-1)==0).mean(),
       'full_zero':(f.max(-1)==0).mean(),
       'preaggregate_straddles_threshold':np.mean([min(x['scores']['full']['raw_values'])<=.05<max(x['scores']['full']['raw_values']) for b in c for x in b])}
    if row['candidate_set']=='pace':
        cond=np.asarray(row['pace_conditions'])
        assert cond.shape==(8,3) and len(set(map(tuple,cond)))==8
        # Coefficients of the balanced factorial, with Walsh basis functions.
        X=2*(cond!=[1.,1.,0])-1
        for bits in range(1,8):
            axis=[j for j in range(3) if bits & (1<<j)]
            label=''.join('LRG'[j] for j in axis)
            t=np.prod(X[:,axis],axis=1)/8
            fc=f@t
            hc=h@t
            a=fc-hc
            d[label+'/full_repeatable']=fc[0]*fc[1]
            d[label+'/delta_repeatable']=a[0]*a[1]
            d[label+'/full_power']=(fc**2).mean()
            d[label+'/delta_power']=(a**2).mean()
            d[label+'/full_cross_sign']=float(np.sign(fc[0])==np.sign(fc[1]))
            d[label+'/short_cross_sign']=float((np.sign(hc)==np.sign(fc[::-1])).mean())
        assert np.isclose(sum(v for k,v in d.items() if k.endswith('/full_power')),d['full_contrast_power'],atol=1e-16)
        only_gripper=np.all(cond[p,:2]==cond[q,:2],axis=-1)&(p!=q)
        hashes=np.array(row['action_sha256'])
        assert (hashes[p[only_gripper]] != hashes[q[only_gripper]]).all()
        d['gripper_only_flip']=np.mean(only_gripper)
    return d


def boot(rows):
    keys=list(rows[0][2])
    eps={}
    for task,ep,d in rows:
        eps.setdefault((task,ep),[]).append([d[k] for k in keys])
    rng=np.random.default_rng(458)
    total=np.zeros((4001,len(keys)))
    for t in sorted({k[0] for k in eps}):
        x=np.array([np.mean(v,axis=0) for k,v in eps.items() if k[0]==t])
        total[0]+=x.sum(0)
        total[1:]+=x[rng.integers(len(x),size=(4000,len(x)))].sum(1)
    metrics=dict(zip(keys,total.T/len(eps)))
    for name,n,d in [('repeatable_delta_over_full','delta_repeatable','full_repeatable'),
                     ('repeatable_delta_frac','delta_repeatable','delta_contrast_power'),
                     ('repeatable_full_frac','full_repeatable','full_contrast_power'),
                     ('offset_frac','delta_offset_power','delta_uncentered_power'),
                     ('gripper_only_given_flip','gripper_only_flip','flip')]:
        if n in metrics:
            a,b=metrics[n],metrics[d]
            if b[0]>0 and np.quantile(b[1:],.025)>0:
                metrics[name]=np.divide(a,b,out=np.full_like(b,np.nan),where=b>0)
    return dict(observations=len(rows),episodes=len(eps),
                metrics={k:[x[0],*np.nanpercentile(x[1:],[2.5,97.5])] for k,x in metrics.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    panels={}
    for folder in ('0-tile-native','1-tile-pace'):
        raw=load(sorted((args.root/folder).glob("gpu*.jsonl")))
        assert len(raw)==(480 if folder.startswith('0') else 160)
        rows=[(r['task'],r['episode'],observation(r)) for r in raw]
        idx=(folder.split('-')[-1])
        panels[idx]=boot(rows)
        if idx=='native':
            panels[idx]['by_position']={k:boot([d for r,d in zip(raw,rows) if r['position']==k]) for k in (15,45,75)}
            panels[idx]['without_threshold_crossing']=boot([x for x in rows if x[2]['preaggregate_straddles_threshold']==0])
            panels[idx]['median_offset_fraction']=float(np.median([x[2]['delta_offset_power']/x[2]['delta_uncentered_power'] for x in rows if x[2]['delta_uncentered_power']]))
            panels['matched_midpoint']=boot([d for r,d in zip(raw,rows) if r['position']==45])
            mid={(r['task'],r['episode'],r['frame']) for r in raw if r['position']==45}
        else:assert mid=={(r['task'],r['episode'],r['frame']) for r in raw}
        panels[idx]['by_task']={t:boot([r for r in rows if r[0]==t]) for t in sorted({r[0] for r in rows})}
        panels[idx]['events']={k:int(round(2*sum(r[2].get(k,0) for r in rows))) for k in ('flip','full_zero','gripper_only_flip') if k in rows[0][2]}
    print(json.dumps(panels,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
