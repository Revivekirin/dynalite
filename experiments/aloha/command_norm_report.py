import json,sys
from pathlib import Path
import numpy as np
from command_stats import read,rms,center,metric,aggregate,episode_summary,json_save

def scene(x,m):
    assert np.array_equal(x['actions'],m['actions']) and np.array_equal(x['partner'],m['partner'])
    d={}
    M=np.asarray(m['matrix_scores'],float)
    idx=np.arange(8)
    partner=m['partner']
    base=M[:,idx,idx]
    tests=dict(command=M[:,partner,idx],background=M[:,idx,partner])
    h=x['cmd_norm']
    if (h>0).all():d['background_norm_ratio']=float(np.mean(x['bg_norm']/h))
    for z in ('matched','random'):
        s=x[z+'_scores']
        raw=x[z+'_values'].reshape(8,2,2,15)
        assert np.allclose(aggregate(raw),s,rtol=1e-6,atol=1e-7)
        tests[z]=s.transpose(1,0,2)
        if (h>0).all():
            r=x[z+'_norm']/h
            d[z+'_norm_ratio']=float(np.mean(r))
            d[z+'_max_relative_error']=float(np.max(np.abs(r-1)))
        d[z+'_alignment']=float(x[z+'_alignment'].mean())
    for j,l in enumerate(('full','short')):
        changes={}
        for name,z in tests.items():
            v=z[...,j]-base[...,j]
            contrast=center(v)
            key=l+'/'+name
            metric(d,key,z[...,j],base[...,j])
            d[key+'/rms']=rms(v)
            e=np.mean(contrast**2)
            changes[name]=rms(contrast)
            d[key+'/contrast_rms']=rms(contrast)
            if e:d[key+'/repeatable_fraction']=float(np.mean(contrast[0]*contrast[1])/e)
        for name in ('matched','random','background'):
            a,b=changes[name],changes['command']
            d[l+'/'+name+'_gt_command']=float(a>b)
            if b:d[l+'/'+name+'_over_command']=a/b
            if a+b:d[l+'/'+name+'_vs_command']=(a-b)/(a+b)
        a,b=changes['matched'],changes['random']
        if a+b:d[l+'/matched_vs_random']=(a-b)/(a+b)
    return d

if __name__=='__main__':
    root,mat=map(Path,sys.argv[1:3])
    partial='--partial' in sys.argv
    rows=[]
    for p in sorted((root/'rows').glob('*.npz')):
        q=mat/'rows'/p.name
        if partial and not q.exists():continue
        x,m=read(p),read(q)
        assert x['meta']['job']==m['meta']['job']
        ep,t=x['meta']['job'][:2]
        rows.append((t,ep,scene(x,m)))
    assert rows and (partial or len(rows)==len(json.loads((root/'manifest.json').read_text())['jobs']))
    r=dict(n=len(rows),partial=partial,summary=episode_summary(rows,200 if partial else 3000))
    json_save(root/('partial.json' if partial else 'summary.json'),r)
    print(r['n'])
