"""Development-only comparison of placements with fresh action pools."""
import numpy as np
from cliffstop_replay import NATIVE, CAP_SHALLOW, replay_candidate, search_space
from exact_action_audit import exact_swap
from future_slots import clean_paths


def inputs(study,item,base):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    acts=[study.action(item,base+i) for i in range(8)]
    zs=[a['generated_latent'] for a in acts]
    ix=study.torch.tensor([5],device=zs[0].device)
    def decode(z):return study.native.extract_action_chunk_from_latent_sequence(z,action_shape=(50,14),action_indices=ix)
    def canonical(z):return replace_latent_with_action_chunk(z.clone(),decode(z),ix)
    cans=[canonical(z) for z in zs]
    res=[z[:,:,5].double()-c[:,:,5].double() for z,c in zip(zs,cans)]
    assert all(study.torch.equal(z[:,:,:5],zs[0][:,:,:5]) for z in zs)
    return acts,zs,decode,canonical,cans,res


def partner(base,k):
    p=np.empty(8,int)
    for i,j in np.random.default_rng(base+90000+k).permutation(8).reshape(-1,2):p[i]=j;p[j]=i
    return p


def seeds(base,k):
    assert 0<=k<=30
    return base+1000+1000*k,base+41000+1000*k


def run(study,item,job,config,data,progress):
    base=job[4]
    acts,zs,decode,_,cans,res=inputs(study,item,base)
    p=partner(base,0)
    plans=search_space({3,4})
    plans.update(native=NATIVE,cap_111=CAP_SHALLOW,cap_121=(("prefix",1),("prefix",2),("prefix",1)),
                 cap_112=(("prefix",1),("prefix",1),("prefix",2)))
    out={'actions':np.array([a['actions'] for a in acts]),'partner':p}
    quality=[]
    signatures=[]
    fs,vs=seeds(base,10)
    for i,a in enumerate(acts):
        for name,z in [('raw',zs[i]),('canonical',cans[i])]:
            values,hashes=replay_candidate(study,{**a,'generated_latent':z},0,plans,fs,vs,8,50,verify=i==0)
            signatures.append(hashes)
            for k,v in values.items():out.setdefault(name+'_'+k,[]).append(v)
        w,*q=exact_swap(zs[i],res[p[i]]-res[i],decode,5)
        emitted=study.native.unnormalize_actions(decode(w).cpu().numpy(),study.stats)[0]
        assert emitted.tobytes()==np.asarray(a['actions']).tobytes()
        quality.append(q)
        x={**a,'generated_latent':w}
        early,_,late,h=clean_paths(study,x,fs)
        signatures.append(h)
        raw=study.score(x,late,vs)
        out.setdefault('swap_native',[]).append(study.aggregate(raw))
        out.setdefault('swap_cap_111',[]).append(study.aggregate(raw[:5]+study.score(x,early[1:],vs)))
        progress(candidate=i+1)
    assert all(h==signatures[0] for h in signatures)
    out['noise_hash']=np.array(signatures[0])
    out['swap_quality']=quality
    return out
