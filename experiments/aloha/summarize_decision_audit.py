"""Summarize the small ALOHA decision pilot, retaining every per-episode metric."""
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path
import numpy as np
from cliffstop_replay import AlohaKinematics

CASES=tuple(4*t+n for t in range(5) for n in (0,1))
PAIR=np.triu_indices(8,1)


def center(x):
    return x-x.mean(axis=-1,keepdims=True)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def agg(x):
    # Last axis holds the retained readings. Full aggregates use their saved GPU score.
    ok=x>.05
    return np.where(ok.mean(-1)>=.5,(ok*x).sum(-1)/np.maximum(1,ok.sum(-1)),0)


def rank(d,key,score,ref):
    score,ref=np.broadcast_arrays(np.atleast_2d(score),np.atleast_2d(ref))
    i,j=PAIR
    dif=np.sign(ref[:,i]-ref[:,j])
    pred=np.sign(score[:,i]-score[:,j])
    mask=(dif!=0)
    unique=((ref==ref.max(-1,keepdims=True)).sum(-1)==1)
    p=score.argmax(-1)
    regret=ref.max(-1)-ref[np.arange(len(ref)),p]
    span=np.ptp(ref,axis=-1)
    d[key+'/top1']=float(np.mean(p==ref.argmax(-1)))
    d[key+'/unique_fraction']=float(unique.mean())
    if unique.any():d[key+'/top1_unique']=float(np.mean((p==ref.argmax(-1))[unique]))
    if mask.any(): d[key+'/pair']=float(np.mean((.5+.5*dif*pred)[mask]))
    weight=np.abs(ref[:,i]-ref[:,j])
    if weight.sum()>0:d[key+'/weighted_pair']=float(((.5+.5*dif*pred)*weight).sum()/weight.sum())
    if (span>0).any(): d[key+'/regret_over_span']=float((regret[span>0]/span[span>0]).mean())
    d[key+'/regret']=float(regret.mean())


def power(d,name,x):
    # Cross-products between different seed blocks avoid the positive sampling bias of a squared sample mean.
    c=center(x)
    var=float(c.var(0,ddof=1).mean())
    d[name+'/contrast_power']=float((c**2).mean())
    d[name+'/contrast_repeatable']=float((c.mean(0)**2).mean()-var/len(x))
    d[name+'/contrast_random']=var
    # Hold marginal variances fixed but remove cross-candidate covariance.
    independent=float((1-1/x.shape[-1])*x.var(0,ddof=1).mean())
    d[name+'/independent_contrast_random']=independent
    if independent: d[name+'/coupled_over_independent']=var/independent
    d[name+'/offset_power']=float((x.mean(-1)**2).mean())
    assert np.isclose(d[name+'/contrast_power'],d[name+'/contrast_repeatable']+var,atol=1e-16)


def cheap(full,short):
    # Axes [block, candidate, future, value]. Values are independent complete predictions.
    # Cost comments denote planner future + value NFE per candidate, excluding the 10 action NFE.
    # No search over branches or seeds. Single-future controls use branch 3 so all depth contrasts
    # hold its input noise and value draw fixed.
    return {
        'f1_v1':agg(short[:,:,2,:1]),                 # 1+1=2
        'f5_v1':agg(full[:,:,2,:1]),                  # 5+1=6
        'f1_v5':agg(short[:,:,2,4:5]),                # 1+5=6; different value seed
        'f111_v111':agg(short[:,:,:,0]),              # 3+3=6
        'f135_v111':agg(full[:,:,:,0]),               # 9+3=12
        'f1_v14':agg(short[:,:,2,:]),                 # 1+14=15
        'f5_v14':agg(full[:,:,2,:]),                  # 5+14=19
        'f111_v333':agg(short[:,:,:,2]),              # 3+9=12
        'f135_v333':agg(full[:,:,:,2]),               # 9+9=18
    }


def inspect(bundle,alias,exact,fk):
    meta=[json.loads(str(x['meta'])) for x in bundle]
    assert [x['candidate'] for x in meta]==list(range(8))
    assert all({**m,'candidate':0}==meta[0] for m in meta)
    get=lambda key:np.asarray([b[key] for b in bundle],dtype=float)
    val=lambda key:get(key+'_score')
    commands=get('actions')
    xyz=fk(commands)
    e=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=-1)
    D=e.mean(axis=(-2,-1))
    G=np.abs(commands[:,None]-commands[None,:])[...,[6,13]]
    d={'ee_mean_pair_mm':D[PAIR].mean(),'ee_farthest_pair_mm':D.max(),'ee_peak_mm':e.max(),'gripper_peak_native_units':G.max()}
    allhashes=set()
    for key in ['f0_hashes','f1_hashes',*[f'r{k}_hashes' for k in range(1,9)]]:
        hs={h for b in bundle for h in b[key]}
        assert len(hs)==(24 if key=='f1_hashes' else 3) and hs.isdisjoint(allhashes)
        allhashes.update(hs)
    for key in bundle[0]:
        if key.endswith('_score'):
            x=get(key[:-6])
            assert x.shape==(8,3,5) and np.isfinite(x).all()
            assert np.allclose(agg(x.reshape(8,15)),get(key),atol=1e-7,rtol=1e-6)
    f,h=[np.stack([val(f'joint{k}_{l}') for k in range(1,9)]) for l in ('full','short')]
    ref=f.mean(0)
    f0=val('f0v0_full')
    g=np.stack([val(f'future{k}') for k in range(1,9)])
    win=f0.argmax()
    fine=val('fine').argmax()
    noise=D[win,g.argmax(-1)].mean()
    joint_noise=D[win,f.argmax(-1)].mean()
    fine_dist=D[win,fine]
    tol=max(fine_dist,noise)
    d.update(tol_noise_mm=noise,tol_joint_noise_mm=joint_noise,tol_fine_mm=fine_dist,tol_max_mm=tol,
             tol_fine_dominant=float(fine_dist>noise),tol_zero=float(tol==0),
             fraction_admissible=(D[win]<=tol).mean(),uniform_random_exceed=(D[win]>tol).mean(),
             first_action_exceed=float(D[win,0]>tol),flat_reference=float(np.ptp(ref)==0),
             ref_span=np.ptp(ref),reference_margin=np.sort(ref)[-1]-np.sort(ref)[-2])
    for k in (1,2,4,8):
        tk=max(fine_dist,D[win,g[:k].argmax(-1)].mean())
        d[f'tol_K{k}']=tk
    r=f[:4].mean(0)
    s=f[4:].mean(0)
    rank(d,'ref_4vs4',r,s)
    power(d,'full',f)
    power(d,'delta',f-h)
    power(d,'future_only',g)
    # Matched F, V varied vs fixed. This includes F-by-V interaction.
    power(d,'change_value_noise',f-g)
    for key in ('f0v0','f0v1','f1v0','f1v1'):
        a,b=val(key+'_full'),val(key+'_short')
        rank(d,'factor/'+key+'/full',a,ref)
        rank(d,'factor/'+key+'/short',b,ref)
        rank(d,'factor/'+key+'/matched',b,a)
    rank(d,'value_sham_vs_actual',bundle[0]['sham'],val('f0v1_full'))
    rank(d,'value_sham_vs_ref',bundle[0]['sham'],ref)
    fr,hr=[np.stack([get(f'joint{k}_{l}') for k in range(1,9)]) for l in ('full','short')]
    methods={'full':f,'short':h,**cheap(fr,hr)}
    held=(f.sum(0)-f)/7
    for name,x in methods.items():
        rank(d,'loso/'+name,x,held)
        rank(d,'matched/'+name,x,f)
        d['loso/'+name+'/ee_mm']=D[x.argmax(-1),held.argmax(-1)].mean()
    local={'full':f0,'short':val('f0v0_short'),
           **{n:x[0] for n,x in cheap(get('f0v0_full')[None],get('f0v0_short')[None]).items()}}
    for name,x in local.items():
        a=x.argmax()
        dist=D[win,a]
        d.update({f'cliff/{name}/flip':float(a!=win),f'cliff/{name}/mm':dist,
                  f'cliff/{name}/exceed':float(dist>tol),f'cliff/{name}/noise_only_exceed':float(dist>noise),
                  f'cliff/{name}/joint_exceed':float(dist>max(joint_noise,fine_dist)),
                  f'cliff/{name}/changed_equal_tol':float(dist==tol and a!=win)})
    # Same total cost of 6 planner calls: 5-step forecast, 5-step value,
    # three short forecasts with a shared value seed, or three independent
    # (future,value) seed draws. The 5 other blocks are always held out.
    triple=(np.arange(8)[:,None]+np.arange(3))%8
    ref5=(f.sum(0)[None]-f[triple].sum(1))/5
    options={n:x for n,x in methods.items()}
    # Aggregate raw values using exactly the same majority rule.
    options['f111_v111_fresh']=agg(hr[triple,:,2,0].transpose(0,2,1))
    for name,x in options.items():
        rank(d,'ref5/'+name,x,ref5)
    # Multiple partitions are descriptive robustness checks, not additional episodes.
    splits=np.asarray(list(combinations(range(8),4)))
    left=f[splits].mean(1)
    right=(f.sum(0)-left*4)/4
    rank(d,'ref_all_halves',left,right)
    rank(d,'short_all_halves',h[splits].mean(1),right)
    # Removing cross-candidate correlation while holding each candidate's
    # empirical score distribution fixed. Each pair uses different seed blocks
    # and a reference from the remaining six, for both arrangements.
    ii,jj=PAIR
    scores=[]
    for k,l in combinations(range(8),2):
        base=(f.sum(0)-f[k]-f[l])/6
        target=np.sign(base[ii]-base[jj])
        mask=target!=0
        if not mask.any():continue
        pairs={}
        for mode,src in [('full',f),('short',h),('cheap',methods['f1_v1'])]:
            for name,u,v in [('common',[k,l],[k,l]),('separate',[k,l],[l,k])]:
                sign=np.sign(src[u][:,ii]-src[v][:,jj])
                pairs[mode+'/'+name]=float((.5+.5*sign[:,mask]*target[mask]).mean())
        scores.append(pairs)
    if scores:
        for key in scores[0]:d['recouple_pair/'+key]=np.mean([row[key] for row in scores])
    # Pairwise/subset CliffStop is a diagnostic. Enumerate all subsets to
    # avoid selecting a favorable one. Keep candidate IDs (tie order) fixed.
    for n in (2,4,8):
        keys=np.asarray(list(combinations(range(8),n)))
        def subpick(x):
            ix=x[...,keys].argmax(-1)
            return keys[np.arange(len(keys)),ix]
        base=subpick(f0)
        refined=subpick(val('fine'))
        rr=subpick(g)
        tn=D[base,rr].mean(0)
        # When all K redraw distances are identical, their mean equals the
        # common distance exactly. Avoid strict comparisons to rounding error.
        vals=D[base,rr]
        tn=np.where(np.ptp(vals,axis=0)==0,vals[0],tn)
        threshold=np.maximum(tn,D[base,refined])
        path=f'subset{n}'
        d[path+'/fine_switched']=(refined!=base).mean()
        d[path+'/zero_tol']=(threshold==0).mean()
        d[path+'/all_pass']=(D[base[:,None],keys].max(-1)<=threshold).mean()
        for name in ('short','f1_v1'):
            prop=subpick(local[name])
            exceeded=D[base,prop]>threshold
            if n==2:
                theorem=(D[base,prop]>0)&(refined==base)&(rr==base).any(axis=0)
                assert np.array_equal(theorem,exceeded)
            d[path+'/'+name+'/flip']=(prop!=base).mean()
            d[path+'/'+name+'/exceed']=exceeded.mean()
    if alias:
        b=alias
        m=json.loads(str(b['meta']))
        assert all(m[k]==meta[0][k] for k in ('task','episode','frame','position','case'))
        assert np.array_equal(commands,b['actions'])
        for k in (1,2):assert np.array_equal(b[f'parity{k}'],[f[k-1,0],h[k-1,0]])
        for k in ('residual_rms','swap_rms','command_pair_rms','max_decode_error'):
            d[k]=b[k].mean()
        partner=b['partner']
        ix=np.where(np.arange(8)<partner)[0]
        assert len(ix)==4 and np.all(partner[partner]==np.arange(8))
        jx=partner[ix]
        effects={}
        for l,level in enumerate(('full','short')):
            raw=(f,h)[l][:2]
            swap=np.stack([b[f'swap{k}'][:,l] for k in (1,2)])
            can=np.stack([b[f'canonical{k}'][:,l] for k in (1,2)])
            path='alias/'+level
            rank(d,path+'/swap_vs_raw',swap,raw)
            rank(d,path+'/canonical_vs_raw',can,raw)
            rank(d,path+'/canonical_vs_reference',can,f[2:].mean(0))
            rank(d,path+'/raw_vs_reference',raw,f[2:].mean(0))
            raw3=f[np.asarray(list(combinations(range(2,8),3)))].mean(1)
            for name,x in (('raw',raw),('canonical',can)):
                rank(d,'ref3/'+name+'_'+level,np.tile(x,(len(raw3),1)),np.repeat(raw3,2,axis=0))
            realgap=raw[:,ix]-raw[:,jx]
            swapgap=swap[:,ix]-swap[:,jx]
            cmd=(realgap+swapgap)/2
            res=(realgap-swapgap)/2
            interaction=(raw[:,ix]+raw[:,jx]-swap[:,ix]-swap[:,jx])/2
            effects[level]={'cmd':cmd,'res':res,'interaction':interaction,'raw':realgap}
            d[path+'/res_gt_cmd']=float((np.abs(res)>np.abs(cmd)).mean())
            d[path+'/swap_ee_mm']=D[swap.argmax(-1),raw.argmax(-1)].mean()
        def sign_loss(a,b):
            w=np.abs(a)
            return ((1-np.sign(a)*np.sign(b))*w).sum()/(2*w.sum()) if w.sum() else None
        for component in ('cmd','res'):
            # The reference contrast is from the other seed block of the approximate factorial.
            target=effects['full'][component][::-1]
            for level in ('full','short'):
                for mode in (component,'raw','canonical'):
                    if mode=='canonical':
                        can=np.stack([b[f'canonical{k}'][:,0 if level=='full' else 1] for k in (1,2)])
                        v=can[:,ix]-can[:,jx]
                    else:v=effects[level][mode]
                    loss=sign_loss(target,v)
                    if loss is not None:d[f'factorial/{component}/{level}/{mode}/weighted_sign_loss']=float(loss)
        effects['diff']={k:x-effects['short'][k] for k,x in effects['full'].items()}
        for level,effect in effects.items():
            for k,x in effect.items():
                d[f'alias/{level}/{k}_power']=float((x**2).mean())
                d[f'alias/{level}/{k}_repeatable']=float((x[0]*x[1]).mean())
        for mode in ('canonical','swap'):
            z=np.stack([b[f'{mode}{k}'] for k in (1,2)])
            rank(d,'alias/'+mode+'/paired_short_vs_full',z[:,:,1],z[:,:,0])
            rank(d,'alias/'+mode+'/full_cross',z[:,:,0],z[::-1,:,0])
            rank(d,'alias/'+mode+'/short_cross',z[:,:,1],z[::-1,:,0])
        rank(d,'parallel',np.stack([b[f'parallel{k}'] for k in (1,2)]),f[2:].mean(0))
        rank(d,'deployed/full',b['deployed'][:,0],ref)
        rank(d,'deployed/short',b['deployed'][:,1],ref)
        rank(d,'deployed/matched',b['deployed'][:,1],b['deployed'][:,0])
        rank(d,'deployed/blind_matched',b['deployed_blind'],b['deployed'][:,0])
        rank(d,'deployed/blind_ref',b['deployed_blind'],ref)
    if exact and alias:
        t=exact
        m=json.loads(str(t['meta']))
        assert all(m[k]==meta[0][k] for k in ('task','episode','frame','position','case'))
        assert np.array_equal(commands,t['actions']) and np.array_equal(partner,t['partner'])
        assert t['copies']>0
        d.update(action_copies=t['copies'],action_tail=t['tail'])
        can2=np.stack([alias[f'canonical{k}'][:,0] for k in (1,2)])
        can34=np.stack([t[f'canonical_full{k}'] for k in (3,4)])
        cancheap=np.stack([t[f'canonical_cheap{k}'] for k in (3,4)])
        mc=can2.mean(0)
        rank(d,'canon_ref/2vs2',can34.mean(0),mc)
        rank(d,'canon_ref/full',can34,mc)
        rank(d,'canon_ref/cheap',cancheap,mc)
        rank(d,'canon_ref/raw_full',f[2:4],mc)
        rank(d,'canon_ref/raw_cheap',agg(hr[2:4,:,0,:1]),mc)
        rank(d,'raw_ref/canon_cheap',cancheap,f[4:].mean(0))
        allcan=np.concatenate([can2,can34])
        rank(d,'canon_ref/mean_vs_raw',allcan.mean(0),f[4:].mean(0))
        power(d,'canonical',allcan)
        rank(d,'exact/shortening_after_swap',t['exact_short'],t['exact_full'])
        rank(d,'exact/shortening_original',h[0],f[0])
        rank(d,'exact/short_swap',t['exact_short'],h[0])
        rank(d,'exact/approx_vs_exact',alias['swap1'][:,0],t['exact_full'])
        d['exact/depth_change_rms']=rms(center(f[0]-h[0]))
        d['exact/alias_depth_interaction_rms']=rms(center((t['exact_full']-t['exact_short'])-(f[0]-h[0])))
        d['exact/full_centered_rms']=rms(center(f[0]))
        rank(d,'exact/fresh_native_full',f[1:],f[0])
        for name in ('exact','quarter','tail_only'):
            a=t[name+'_full']
            pick=a.argmax()
            w=f[0].argmax()
            key='exact/'+name
            rank(d,key,a,f[0])
            rank(d,key+'_vs_ref',a,f[1:].mean(0))
            d[key+'/centered_rms']=rms(center(a-f[0]))
            d[key+'/winner_mm']=D[w,pick]
            d[key+'/winner_peak_mm']=e[w,pick].max()
            d[key+'/winner_peak_gripper']=G[w,pick].max()
            # Adding a second encoding of each command to a pool of 8 cannot
            # change the set of available commands. A tie keeps the old winner.
            duplicated=np.concatenate([f[0],a]).argmax()%8
            d[key+'/duplicate_changes_choice']=float(duplicated!=w)
            for j,metric in enumerate(('coords_reverted','relative_error','norm_retained')):
                d[key+'/'+metric]=t[name+'_quality'][:,j].mean()
        d['exact/raw_vs_shallow_winner_mm']=D[f[0].argmax(),h[0].argmax()]
        d['exact/alias_gt_depth']=float(d['exact/exact/centered_rms']>d['exact/depth_change_rms'])
        rank(d,'canon_ref/short',np.stack([alias[f'canonical{k}'][:,1] for k in (1,2)]),can34.mean(0))
        rank(d,'canon_ref/full12',can2,can34.mean(0))
    for k in list(d):d[k]=float(d[k])
    return dict(meta=meta[0],metrics=d,reference=ref.tolist(),winner=int(win),
                short_winner=int(val('f0v0_short').argmax()),fine_winner=int(fine),
                full_winners=f.argmax(-1).tolist(),short_winners=h.argmax(-1).tolist())


def donor_summary(row,b,alias,exact,bundle):
    m=json.loads(str(b['meta']))
    assert all(m[k]==row['meta'][k] for k in ('task','episode','frame','position','case'))
    assert np.array_equal(b['actions'],alias['actions'])
    d=row['metrics']
    f=b['scores']
    assert f.shape==(3,8) and np.isfinite(f).all()
    assert len(set(b['donor_seeds']))==3 and min(b['donor_seeds'])>202
    d['donor/ref_norm_retained']=float(b['quality'][:,:,2].mean())
    d['donor/ref_reverted']=float(b['quality'][:,:,0].mean())
    ref=f.mean(0)
    d['donor/ref_span']=float(np.ptp(ref))
    rank(d,'donor/self_loso',f,(f.sum(0)-f)/2)
    def both(name,v):
        rank(d,'donor/'+name,v,ref)
        for j in range(3):rank(d,f'donor{j}/'+name,v,f[j])
    for l,mode in enumerate(('full','short')):
        can=np.stack([alias[f'canonical{k}'][:,l] for k in (1,2)])
        natural=np.stack([[x[f'joint{k}_{mode}_score'] for x in bundle] for k in (1,2)])
        both('canonical_'+mode,can)
        both('raw_'+mode,natural)
    both('canonical_cheap',np.stack([exact[f'canonical_cheap{k}'] for k in (3,4)]))
    both('raw_cheap',agg(np.array([[x[f'joint{k}_short'][0,:1] for x in bundle] for k in (3,4)])))
    both('default_full',alias['deployed'][:,0])
    both('default_short',alias['deployed'][:,1])
    row['donor_winners']=f.argmax(-1).tolist()


def logged_summary(row,b):
    m=json.loads(str(b['meta']))
    assert all(m[k]==row['meta'][k] for k in ('task','episode','frame','position','case'))
    d=row['metrics']
    z=b['predicted']
    target=b['target']
    assert z.shape==(9,2,2,14) and target.shape==(14,) and np.isfinite(z).all()
    d['logged/quantization_max']=float(b['logged_quantization_abs_max'])
    d['logged/donor_norm_retained']=float(b['quality'][:,2].mean())
    for l,name in enumerate(('short','full')):
        for idx,k in [(np.r_[0:6,7:13],'arm'),([6,13],'gripper')]:
            x=z[:,:,l,:][...,idx]
            err=np.abs(x-target[idx])
            path=f'logged/{name}/{k}'
            d[path+'/canonical_mae']=float(err[0].mean())
            d[path+'/donor_mae']=float(err[1:].mean())
            d[path+'/mae_change']=float(err[1:].mean()-err[0].mean())
            d[path+'/forecast_shift']=float(np.abs(x[1:]-x[0]).mean())
            d[path+'/seed_shift']=float(np.abs(x[0,0]-x[0,1]).mean())


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('xml',type=Path)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    root=args.directory
    fk=AlohaKinematics(args.xml)
    rows=[]
    files={}
    for case in CASES:
        paths=[root/f'case{case:02}_candidate{i}.npz' for i in range(8)]
        alias=root/f'alias{case:02}.npz'
        if args.partial and not all(p.exists() for p in paths):continue
        a=read(alias) if (alias.exists() or not args.partial) else None
        exact=root/f'exact{case:02}.npz'
        ex=read(exact) if (exact.exists() or not args.partial) else None
        bundle=[read(p) for p in paths]
        row=inspect(bundle,a,ex,fk)
        dp=root/f'donor{case:02}.npz'
        donor=read(dp) if (dp.exists() or not args.partial) else None
        if donor and ex and a:
            donor_summary(row,donor,a,ex,bundle)
            paths.append(dp)
        lp=root/f'logged{case:02}.npz'
        log=read(lp) if (lp.exists() or not args.partial) else None
        if log:
            logged_summary(row,log)
            paths.append(lp)
        for blob,script in [(row,'decision_audit.py'),(a,'action_alias_audit.py'),(ex,'exact_action_audit.py'),(log,'logged_action_audit.py'),(donor,'donor_reference.py')]:
            if blob:
                m=blob['meta'] if blob is row else json.loads(str(blob['meta']))
                assert m['code']==hashlib.sha256(Path(__file__).with_name(script).read_bytes()).hexdigest()

        assert row['meta']['case']==case
        rows.append(row)
        for path in paths+([alias] if a else [])+([exact] if ex else []):
            files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert rows and len(set(r['meta']['episode'] for r in rows))==len(rows)
    assert len(set(r['meta']['code'] for r in rows))==1
    keys=sorted(set().union(*(r['metrics'] for r in rows)))
    summary={}
    for k in keys:
        x=np.array([r['metrics'][k] for r in rows if k in r['metrics']])
        summary[k]=dict(n=len(x),mean=x.mean().item(),median=float(np.median(x)))
    print(json.dumps(dict(partial=args.partial,summary=summary,rows=rows,files=files),indent=2,allow_nan=False))

if __name__=='__main__':main()
