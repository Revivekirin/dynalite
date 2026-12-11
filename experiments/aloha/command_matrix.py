"""Cross every physical command with every action-slot residual for one observation.

Each row is a command. Each column supplies a residual from one of the eight
generated actions. All columns are evaluated with exactly the same noise.
The diagonal is the natural candidate. Using the same column for several rows
compares different commands with the same intended background.
"""
import hashlib
import numpy as np
from cliffstop_replay import explicit_future, search_space
from command_encoding import replace, permute
from command_grid import inputs, partner, seeds
from future_slots import clean_paths


def paired(study,a,fs,vs,placements=(),verify=False):
    early,_,late,hashes=clean_paths(study,a,fs)
    f=study.score(a,late,vs)
    s=f[:5]+study.score(a,early[1:],vs)
    if verify:
        orig=study.official_futures(a,fs)
        cap,_,_,_=clean_paths(study,a,fs,full=False)
        assert all(study.torch.equal(u,v) for u,v in zip(orig,late))
        assert all(study.torch.equal(u,v) for u,v in zip(cap,early))
        assert all(study.torch.equal(u,v) for u,v in zip(s,study.score(a,cap,vs)))
    other={}
    for name in placements:
        plan=search_space({4})[name]
        branch,levels=next((j,kv[1]) for j,kv in enumerate(plan) if len(kv[1])==2)
        sample,trace=explicit_future(study,a,fs+branch,[i/9 for i in levels])
        assert trace['initial_noise_sha256']==hashes[branch] and trace['calls']==2
        r=s.copy()
        r[branch*5:(branch+1)*5]=study.score(a,[sample],vs)
        other[name]=study.aggregate(r)
    raw=np.array([[float(v.item()) for v in g] for g in (f,s)],np.float32).reshape(2,3,5)
    score=np.array([study.aggregate(f),study.aggregate(s)],np.float32)
    return raw,score,tuple(hashes),other


def full(study,a,fs,vs):
    _,_,late,hashes=clean_paths(study,a,fs)
    return study.aggregate(study.score(a,late,vs)),tuple(hashes)


def build(study,item,base,donor_count):
    acts,zs,decode,canonical,cans,res=inputs(study,item,base)
    donors=[study.action(item,base+100+j)['generated_latent'] for j in range(donor_count)]
    outside=[z[:,:,5].double()-canonical(z)[:,:,5].double() for z in donors]
    ts=[decode(z) for z in zs]
    mean=study.torch.stack(res).mean(0)
    pert=partner(base,0)
    out=dict(actions=np.array([a['actions'] for a in acts]),partner=pert,partner2=partner(base,1),
             per_candidate_residual_rms=np.array([float(r.square().mean().sqrt()) for r in res]),
             mean_residual_rms=np.array(float(mean.square().mean().sqrt())),
             command_spread=np.array(np.std(np.array([t.cpu().numpy() for t in ts]),axis=0).mean()))
    mods={}
    for i in range(8):
        # Including the diagonal in this check verifies the new constructor exactly.
        bank={**{f'pool{j}':r for j,r in enumerate(res)},**{f'out{j}':r for j,r in enumerate(outside)},
              'canonical':mean*0,'mean':mean,'quarter':.75*res[i]+.25*res[pert[i]]}
        for name,bg in bank.items():
            x,q=replace(study,acts[i],ts[i],bg,decode)
            out.setdefault(name+'_quality',[]).append(q)
            if name==f'pool{i}':
                assert study.torch.equal(x['generated_latent'],zs[i])
            mods[name,i]=x
        mods['perm',i]=permute(study,acts[i],decode)
        a=mods['canonical',i]
        assert study.torch.equal(permute(study,a,decode)['generated_latent'],a['generated_latent'])
        # The naive tiling is a separate rounding control, not used in the exact matrix.
        mods['tile',i]={**acts[i],'generated_latent':cans[i]}
    return acts,mods,out


def run(study,item,job,config,data,progress):
    base=job[4]
    K=config.get('refs',4)
    reps=config.get('reps',2)
    nm=config.get('matrix_blocks',2)
    placements=config.get('placements',[])
    modes=config.get('modes',['canonical','mean','perm','quarter'])
    assert 0<=nm<=reps<=2 and 1<=K<=4
    acts,mods,out=build(study,item,base,K)
    sign={}
    def check(k,h):
        if k not in sign:
            assert set(h).isdisjoint(u for other in sign.values() for u in other)
            sign[k]=h
        assert sign[k]==h
    def collect(name,v):out.setdefault(name,[]).append(v)
    # Independent reference draws, paired by noise across the two reference definitions.
    for j in range(K):
        fs,vs=seeds(base,6+j)
        for kind in config.get('references',['raw','donor']):
            scores=[]
            for i,a in enumerate(acts):
                x=mods[f'out{j}',i] if kind=='donor' else (a if kind=='raw' else mods[kind,i])
                value,h=full(study,x,fs,vs)
                check(6+j,h);scores.append(value)
            collect('reference_'+kind,scores)
        progress(stage='reference',rep=j+1)
    for k in range(reps):
        fs,vs=seeds(base,4+k)
        # Evaluate the natural diagonal once, then reuse it in the matrix.
        diag=[]
        for kind in ['raw',*modes]:
            vals=[]
            for i,a in enumerate(acts):
                x=a if kind=='raw' else mods[kind,i]
                grid=placements if kind in config.get('placement_modes',['raw','canonical','mean']) else ()
                val=paired(study,x,fs,vs,grid,verify=(i==0 and k==0 and kind=='raw'))
                check(4+k,val[2])
                vals.append(val)
            if kind=='raw':diag=vals
            collect('values_'+kind,[v[0] for v in vals]);collect('scores_'+kind,[v[1] for v in vals])
            for g in vals[0][3]:
                collect('placement_'+kind+'_'+g,[v[3][g] for v in vals])
            progress(stage=kind,rep=k+1)
        if k<nm:
            v=np.empty((8,8,2,3,5),np.float32);s=np.empty((8,8,2),np.float32)
            for i in range(8):
                for j in range(8):
                    raw,score,h,_=diag[i] if j==i else paired(study,mods[f'pool{j}',i],fs,vs)
                    check(4+k,h)
                    v[i,j]=raw;s[i,j]=score
                progress(stage='matrix',rep=k+1,command=i+1)
            collect('matrix_values',v);collect('matrix_scores',s)
        else:
            vals=[paired(study,mods[f'pool{out["partner"][i]}',i],fs,vs) for i in range(8)]
            for v in vals:check(4+k,v[2])
            collect('swap_values',[v[0] for v in vals]);collect('swap_scores',[v[1] for v in vals])
    out['noise_hash']=np.array([sign[k] for k in sorted(sign)])
    return out
