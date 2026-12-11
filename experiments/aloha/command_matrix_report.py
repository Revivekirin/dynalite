"""Decision fidelity, crossed command/background ANOVA, and assignment analysis."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from cliffstop_replay import AlohaKinematics
from command_stats import read,aggregate,center,rms,metric,compare,dist_matrix,episode_summary,json_save

ALL=np.array(list(permutations(range(8))),dtype=np.int8)
IDS=np.arange(8)


def decomp(M):
    offset=M.mean((-2,-1),keepdims=True)
    command=M.mean(-1,keepdims=True)-offset
    background=M.mean(-2,keepdims=True)-offset
    interaction=M-offset-command-background
    centered=M-offset
    energies=sum((g**2).mean() for g in (command,background,interaction))
    assert np.isclose((centered**2).mean(),energies,rtol=1e-8,atol=1e-20)
    return dict(command=command,background=background,interaction=interaction,total=centered)


def energy(d,key,M):
    cs=decomp(M)
    denom=(cs['total']**2).mean()
    for k,g in cs.items():
        path='anova/'+key+'/'+k
        v=(g**2).mean()
        d[path+'/energy']=v
        if denom>0:d[path+'/share']=v/denom
        if len(g)==2:
            d[path+'/repeatable_energy']=(g[0]*g[1]).mean()
            if v>0:d[path+'/repeatable_fraction']=(g[0]*g[1]).mean()/v
    return cs


def assignments(d,matrix):
    # Evaluate all 40,320 assignments of the same 8 observed backgrounds,
    # with each background used exactly once per assignment.
    # Values are cached cell scores, not new rollouts or independent samples.
    paths=[[],[]]
    for seed in matrix:
        for l in (0,1):
            paths[l].append(seed[IDS[None,:],ALL,l].argmax(-1))
    p,q=map(np.stack,paths)
    freq=lambda x:np.stack([np.bincount(w,minlength=8)/len(w) for w in x])
    f,h=freq(p),freq(q)
    d.update({'assignment/same_schedule_input_agreement':(p==q).mean(),
              'assignment/disjoint_input_agreement':(f*h).sum(-1).mean(),
              'assignment/full_full_disjoint':(f*f).sum(-1).mean(),
              'assignment/short_short_disjoint':(h*h).sum(-1).mean(),
              'assignment/winner_tv':(.5*np.abs(f-h).sum(-1)).mean(),
              'assignment/full_modal_fraction':f.max(-1).mean(),
              'assignment/full_original_survives':(p==p[:,:1]).mean(),
              'assignment/full_original_is_mode':(p[:,0]==f.argmax(-1)).mean()})
    if len(p)>1:
        d['assignment/change_seed_same_input']=(p[0]==p[1]).mean()
        d['assignment/change_seed_short_v_full']=(q==p[::-1]).mean()
        d['assignment/change_seed_and_input']=(f*h[::-1]).sum(-1).mean()


def pairing(d,M,target,lvl):
    # Holding each row's exact score distribution fixed, change only whether
    # the same background is used for all commands. For random bijections
    # the two donors in a pair are uniformly distributed over ordered,
    # distinct indices. Also report independent draws with replacement.
    i,j=np.triu_indices(8,1)
    off=np.where(~np.eye(8,dtype=bool))
    expect=np.sign(target[i]-target[j])
    eligible=(expect!=0)
    accum={}
    for z in M:
        g=z.mean(-1)
        truth=g[i]-g[j]
        common=z[i]-z[j]
        cross=z[i,:,None]-z[j,None,:]
        separate=cross[:,off[0],off[1]]
        assert np.allclose(common.mean(-1),truth,atol=1e-14)
        assert np.allclose(separate.mean(-1),truth,atol=1e-14)
        suffix='pairing/'+lvl+'/'
        vc=common.var(-1).mean()
        vi=cross.reshape(28,64).var(-1).mean()
        assert np.isclose(vi,(z[i].var(-1)+z[j].var(-1)).mean(),rtol=1e-8,atol=1e-18)
        def add(k,x):accum.setdefault(suffix+k,[]).append(x)
        add('common_variance',vc);add('independent_variance',vi)
        if vi:add('variance_ratio',vc/vi)
        if eligible.any():
            cs=[]
            for name,h in [('common',common),('separate',separate),('independent',cross.reshape(28,64))]:
                q=(.5+.5*expect[eligible,None]*np.sign(h[eligible])).mean()
                cs.append(q)
                add(name+'_pair',q)
            add('pair_gain',cs[0]-cs[1])
            diag=np.diag(z)
            natural=(.5+.5*expect[eligible]*np.sign((diag[i]-diag[j])[eligible])).mean()
            add('natural_pair',natural)
            add('natural_minus_separate_pair',natural-cs[1])
            add('common_minus_natural_pair',cs[0]-natural)
        common_choice=z.argmax(0)
        sep_choice=z[IDS[None,:],ALL].argmax(-1)
        tar=target.argmax()
        for name,choice in [('common',common_choice),('separate',sep_choice)]:
            add(name+'_top1',(choice==tar).mean())
            add(name+'_regret',target.max()-target[choice].mean())
        add('top1_gain',(common_choice==tar).mean()-(sep_choice==tar).mean())
        v=float(np.diag(z).argmax()==tar)
        add('natural_minus_separate_top1',v-(sep_choice==tar).mean())
        add('common_minus_natural_top1',(common_choice==tar).mean()-v)
    for k,v in accum.items():d[k]=float(np.mean(v))


def methods(x,d,dist):
    tests={}
    get=lambda name:np.asarray(x[name],dtype=float)
    for name in [k[7:] for k in x if k.startswith('scores_')]:
        raw=get('values_'+name)
        scores=get('scores_'+name)
        assert raw.shape==(*scores.shape,3,5) and scores.shape[1:]==(8,2)
        reagg=aggregate(raw.reshape(*scores.shape,15))
        assert np.allclose(scores,reagg,rtol=1e-6,atol=1e-7)
        tests[name+'/full']=scores[...,0]
        tests[name+'/short']=scores[...,1]
        tests[name+'/cheap']=aggregate(raw[:,:,0,0,:1])
        tests[name+'/three']=aggregate(raw[:,:,1,:,0])
        tests[name+'/deeper']=aggregate(raw[:,:,0,2,:1])
        tests[name+'/value5']=aggregate(raw[:,:,1,2,4:])
    for k in x:
        if k.startswith('placement_'):
            name,level=k[len('placement_'):].split('_',1)
            tests[name+'/'+level]=get(k)
        if k.startswith('probe_'):tests['probe/'+k[6:]]=get(k)
    swap=[]
    if 'matrix_scores' in x:
        M=get('matrix_scores')
        m=len(M)
        assert M.shape[1:]==(8,8,2)
        assert np.array_equal(M[:,IDS,IDS],x['scores_raw'][:m])
        raw=get('matrix_values')
        assert np.array_equal(raw[:,IDS,IDS],x['values_raw'][:m])
        assert np.allclose(aggregate(raw.reshape(*M.shape,15)),M,rtol=1e-6,atol=1e-7)
        from command_budget import compute
        compute(x,d)
        assignments(d,M)
        components={}
        for key,z in [('full',M[:,:,:,0]),('short',M[:,:,:,1]),('delta',M[:,:,:,0]-M[:,:,:,1])]:
            cs=energy(d,key,z)
            components[key]=cs
            if key=='delta':continue
            pairing(d,z,x['reference_donor'].mean(0),key)
            C=z.mean(-1);R=z.mean(-2)
            diag=z[:,IDS,IDS]
            tests['row/'+key]=C
            tests['column/'+key]=R
            tests['anchor/'+key]=z[:,:,0]
            tests['subtracted/'+key]=diag-z[:,0,:]
            tests['blind/'+key]=z[:,0,:]
            tests['swap2/'+key]=z[:,IDS,x['partner2']]
            for h,v in [('command',C),('background',R),('additive',C+R)]:
                metric(d,'explains/'+key+'/'+h,v,diag)
            if m==2:
                metric(d,'row_repeat/'+key,C,C[::-1],dist)
                metric(d,'column_repeat/'+key,R,R[::-1])
        for key in ('command','background','interaction'):
            full=rms(components['full'][key])
            if full:d['relative_depth_rms/'+key]=rms(components['delta'][key])/full
        diag=M[:,IDS,IDS]
        swap.append(M[:,IDS,x['partner']])
        z=raw[:,:,:,1,0,:1]
        tests['anchor/cheap']=aggregate(z[:,:,0,:])
        tests['subtracted/cheap']=aggregate(z[:,IDS,IDS,:])-aggregate(z[:,0,:,:])
        # Three one-step forecasts, with different initial noise and backgrounds 0,1,2.
        tests['rotate/three']=aggregate(np.stack([raw[:,:,j,1,j,0] for j in range(3)],axis=-1))
        tests['anchor/three']=aggregate(raw[:,:,0,1,:,0])
        metric(d,'row/short_vs_full',tests['row/short'],tests['row/full'])
        if m==2:metric(d,'row/short_vs_other_full',tests['row/short'],tests['row/full'][::-1])
    if 'swap_scores' in x:swap.append(get('swap_scores'))
    if swap:
        a=np.concatenate(swap)
        tests['swap/full']=a[...,0];tests['swap/short']=a[...,1]
    return tests


def scene(x,fk):
    d={}
    acts=x['actions']
    assert acts.shape==(8,50,14)
    dist=dist_matrix(fk,acts)
    d['ee_spread_mm']=dist[np.triu_indices(8,1)].mean()
    d['command_spread']=float(x['command_spread'])
    d['residual_rms']=x['per_candidate_residual_rms'].mean()
    d['mean_residual_rms']=float(x['mean_residual_rms'])
    assert np.unique(x['noise_hash']).size==x['noise_hash'].size
    for group in ('pool','out','canonical','mean','quarter'):
        a=np.stack([x[k] for k in x if k.startswith(group) and k.endswith('_quality')])
        d[group+'/shrink_fraction']=a[...,1].mean()/700
        d[group+'/removed_fraction']=a[...,2].mean()/700
        d[group+'/edit_rms']=a[...,3].mean()
        d[group+'/max_edit']=a[...,4].max()
    tests=methods(x,d,dist)
    raw=tests['raw/full']
    if len(raw)>1:metric(d,'seed_repeat',raw,raw[::-1],dist)
    for name,z in tests.items():
        if name.endswith('/full'):
            short=tests.get(name[:-4]+'short')
            if short is not None:metric(d,'depth/'+name.split('/')[0],short,z,dist)
        if name.startswith(('swap/','swap2/','perm/','canonical/','mean/','quarter/','tile/')) and name.endswith(('/full','/short')):
            ref=tests['raw/'+name.split('/')[1]][:len(z)]
            metric(d,'input/'+name,z,ref,dist)
            d['input/'+name+'/contrast_rms']=rms(center(z-ref))
    d['depth/raw/contrast_rms']=rms(center(tests['raw/short']-raw))
    for arm in ('swap','perm','mean','canonical','quarter'):
        k='input/'+arm+'/full'
        if k+'/contrast_rms' in d:
            d['change/'+arm+'_gt_depth']=float(d[k+'/contrast_rms']>d['depth/raw/contrast_rms'])
            compare(d,'change/'+arm+'_minus_depth',k,'depth/raw')
            compare(d,'change/'+arm+'_minus_seed',k,'seed_repeat')
    refs={k[len('reference_'):]:np.asarray(x[k],dtype=float) for k in x if k.startswith('reference_')}
    metric(d,'reference/raw_vs_donor',refs['raw'].mean(0),refs['donor'].mean(0),dist)
    for ref,samples in refs.items():
        target=samples.mean(0)
        d[ref+'/span']=np.ptp(target)
        if len(samples)>1:
            metric(d,'reference/'+ref+'/repeat',samples,(samples.sum(0)-samples)/(len(samples)-1),dist)
            metric(d,'reference/'+ref+'/halves',samples[::2].mean(0),samples[1::2].mean(0),dist)
        for name,z in tests.items():metric(d,'ref/'+ref+'/'+name,z,target,dist)
        for name in ('canonical','mean','anchor','rotate','subtracted','row','perm','quarter'):
            for l in ('full','short','cheap','three'):
                compare(d,'diff/'+ref+'/'+name+'_minus_raw/'+l,'ref/'+ref+'/'+name+'/'+l,'ref/'+ref+'/raw/'+l)
            for l in ('short','cheap','three'):
                compare(d,'diff/'+ref+'/'+name+'/'+l+'_minus_full','ref/'+ref+'/'+name+'/'+l,'ref/'+ref+'/'+name+'/full')
        for l in ('cheap','three','short','full'):
            compare(d,'diff/'+ref+'/mean_minus_canonical/'+l,'ref/'+ref+'/mean/'+l,'ref/'+ref+'/canonical/'+l)
        for name in tests:
            if '/grid_' in name:
                compare(d,'diff/'+ref+'/'+name+'_minus_short','ref/'+ref+'/'+name,'ref/'+ref+'/'+name.split('/')[0]+'/short')
    return {k:float(v) for k,v in d.items()}


def report(root,partial=False):
    cfg=json.loads((root/'manifest.json').read_text())
    fk=AlohaKinematics(Path(cfg['robot_xml']))
    rows=[]
    for p in sorted((root/'rows').glob('*.npz')):
        x=read(p)
        ep,t,*_=x['meta']['job']
        try:d=scene(x,fk)
        except Exception as e:raise RuntimeError(str(p)) from e
        rows.append((t,ep,d))
    assert rows and (partial or len(rows)==len(cfg['jobs']))
    return dict(n=len(rows),partial=partial,summary=episode_summary(rows,200 if partial else 3000))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    r=report(args.root,args.partial)
    json_save(args.root/('partial.json' if args.partial else 'summary.json'),r)
    print(r['n'])
