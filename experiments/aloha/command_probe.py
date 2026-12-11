"""Exploratory probes for close candidates using a single future and a single value draw.

Candidate actions returned for execution never change. 'action' variants ask
the model about extrapolated commands. 'future' variants leave the action
input untouched and rescale the contrast of the first predicted futures
before the value call. The modified forecasts are scoring probes only.
"""
import copy
import numpy as np
from command_grid import inputs,seeds
from command_encoding import replace


def one_value(study,a,s,vs):
    return float(study.native.get_value_prediction(study.cfg,study.planner,copy.deepcopy(a['data_batch']),[s],
        seed=vs,randomize_seed=False,num_denoising_steps_value=1,use_ensemble_value_predictions=False)['value_prediction'])


def bank(study,actions,background):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    t=study.torch
    z=[a['generated_latent'] for a in actions]
    ix=t.tensor([5],device=z[0].device)
    def decode(x):return study.native.extract_action_chunk_from_latent_sequence(x,action_shape=(50,14),action_indices=ix)
    ts=[decode(x) for x in z]
    cans=[replace_latent_with_action_chunk(x.clone(),s,ix) for x,s in zip(z,ts)]
    r=[x[:,:,5].double()-q[:,:,5].double() for x,q in zip(z,cans)]
    avg=t.stack(r).mean(0)
    slots=t.stack([q[:,:,5] for q in cans])
    diff=slots-slots.mean(0)
    orig=t.stack([x[:,:,5] for x in z])
    # Ratio of original dispersion to dispersion in the copies of the actual command.
    ratio=float((orig-orig.mean(0)).square().sum().sqrt()/diff.square().sum().clamp_min(1e-25).sqrt())
    states={}
    for bg in background:
        if bg=='raw':states[bg]=actions
        else:
            assert bg in ('mean','canonical')
            b=avg if bg=='mean' else avg*0
            states[bg]=[replace(study,x,s,b,decode)[0] for x,s in zip(actions,ts)]
    return states,diff,ratio


def scale_action(items,diff,lam):
    if lam==1:return items
    ret=[]
    for i,a in enumerate(items):
        z=a['generated_latent'].clone()
        z[:,:,5]=z[:,:,5]+(lam-1)*diff[i]
        ret.append({**a,'generated_latent':z})
    return ret


def whole_diff(study,items):
    slots=study.torch.stack([x['generated_latent'][:,:,5] for x in items])
    return slots-slots.mean(0)


def scale_future(study,states,lam):
    if lam==1:return states
    m=study.torch.stack([x[:,:,6:10] for x in states]).mean(0)
    ret=[]
    for s in states:
        w=s.clone()
        w[:,:,6:10]=m+lam*(s[:,:,6:10]-m)
        ret.append(w)
    return ret


def forecast(study,items,fs):
    return [study.future(x,fs,1)[0] for x in items]


def probe_set(study,acts,fs,vs,probes,common=True):
    # name of a probe is background:stage:factor. Functions reused only when the
    # shared sets of 8 forecasts are bitwise the same by construction.
    banks,diffs,ratio=bank(study,acts,{name.split(':')[0] for name in probes})
    futures={}
    out={}
    for pname in probes:
        bg,stage,size=pname.split(':')
        assert stage in ('action','future','whole')
        lam=ratio if size=='radius' else float(size)
        p=lam if stage!='future' else 1.
        key=bg,p,stage=='whole'
        delta=whole_diff(study,banks[bg]) if stage=='whole' else diffs
        if key not in futures:futures[key]=forecast(study,scale_action(banks[bg],delta,p),fs)
        v=scale_future(study,futures[key],lam) if stage=='future' else futures[key]
        out[pname]=np.array([one_value(study,a,z,vs if common else vs+20*(i+1)) for i,(a,z) in enumerate(zip(acts,v))])
    return ratio,out


def panel():
    probes=[]
    for bg in ('raw','canonical','mean'):
        probes.append(f'{bg}:future:1')
        for layer in ('action','future'):
            for k in ('4','radius','-4','0.25'):
                probes.append(f'{bg}:{layer}:{k}')
    probes.append('raw:action:0')
    return probes


def run(study,item,job,config,data,progress):
    base=job[4]
    acts=[study.action(item,base+i) for i in range(8)]
    probes=config.get('probes',panel())
    out={'actions':np.array([a['actions'] for a in acts])}
    for k in (4,5):
        fs,vs=seeds(base,k)
        ratio,s=probe_set(study,acts,fs,vs,probes)
        out['radius']=ratio
        for name,a in s.items():out.setdefault(name,[]).append(a)
        progress(stage='probe',rep=k-3)
    return out
