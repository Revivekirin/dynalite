"""Follow-up to the residual-swap pilot. Enforce byte-identical emitted commands."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from decision_audit import seed
from future_slots import DATA_REV, asset_manifest, clean_paths, episode_panel, read_observation


def bits(t):
    import torch
    assert t.dtype==torch.float32
    return t.contiguous().view(torch.int32)


def exact_swap(z,delta,decode,idx):
    """Correct float32 rounding, reverting unresolved coordinates to their original copies."""
    import torch
    slot=z[:,:,idx]
    aim=(slot.double()+delta).float()
    target=decode(z).flatten()
    count=target.numel()
    n,start=divmod(slot.numel(),count)
    end=n*count
    values=aim.flatten().clone()
    mat=values[:end].view(n,count)
    src=slot.flatten()[:end].view(n,count)
    w=z.clone()
    # Iteratively adjust individual copies, without modifying matched coordinates.
    for j in range(n):
        w[:,:,idx]=values.view(slot.shape)
        now=decode(w).flatten()
        missing=bits(now)!=bits(target)
        if not bool(missing.any()):break
        mat[j]+=torch.where(missing,(target-now)*n,0.)
    w[:,:,idx]=values.view(slot.shape)
    missing=bits(decode(w).flatten())!=bits(target)
    mat[:,missing]=src[:,missing]
    w[:,:,idx]=values.view(slot.shape)
    assert torch.equal(bits(decode(w)),bits(decode(z)))
    relerr=float((w[:,:,idx]-aim).double().norm()/delta.norm().clamp_min(1e-30))
    retained=float((w[:,:,idx]-slot).double().norm()/delta.norm().clamp_min(1e-30))
    return w,float(missing.float().mean()),relerr,retained


def run(study,item,case):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    t=study.torch
    acts=[study.action(item,195+i) for i in range(8)]
    zs=[a['generated_latent'] for a in acts]
    idx=acts[0]['latent_indices']['action_latent_idx']
    assert idx==5
    ix=t.tensor([idx],device=zs[0].device)
    def decode(z):return study.native.extract_action_chunk_from_latent_sequence(z,action_shape=(50,14),action_indices=ix)
    def emit(z):return study.native.unnormalize_actions(decode(z).float().cpu().numpy(),study.stats)[0]
    cans=[replace_latent_with_action_chunk(z.clone(),decode(z),ix) for z in zs]
    rs=[z[:,:,idx].double()-c[:,:,idx].double() for z,c in zip(zs,cans)]
    partner=np.empty(8,int)
    for i,j in np.random.default_rng(990+case).permutation(8).reshape(-1,2):partner[i]=j;partner[j]=i
    n,tail=divmod(rs[0].numel(),700)
    out=dict(copies=n,tail=tail,partner=partner,actions=np.array([a['actions'] for a in acts]))
    def add(k,v):out.setdefault(k,[]).append(v)
    for i,(a,z) in enumerate(zip(acts,zs)):
        assert emit(z).tobytes()==np.asarray(a['actions']).tobytes()
        delta=rs[partner[i]]-rs[i]
        # This last partial copy is entirely discarded by the public action decoder.
        tdelta=delta.flatten().clone()
        tdelta[:n*700]=0
        fs,vs=seed(case,0,1),seed(case,1,1)
        for name,diff in [('exact',delta),('quarter',delta*.25),('tail_only',tdelta.reshape(delta.shape))]:
            w,frac,err,retained=exact_swap(z,diff,decode,idx)
            assert emit(w).tobytes()==np.asarray(a['actions']).tobytes()
            add(name+'_quality',[frac,err,retained])
            early,_,late,_=clean_paths(study,{**a,'generated_latent':w},fs)
            raw=study.score(a,late,vs)
            add(name+'_full',study.aggregate(raw))
            if name=='exact':
                add(name+'_short',study.aggregate(raw[:5]+study.score(a,early[1:],vs)))
        # Extra disjoint references for the command-only interface. Read the genuine
        # cheapest 1+1 policy from branch one, independent of the other two futures.
        for k in (3,4):
            early,_,late,_=clean_paths(study,{**a,'generated_latent':cans[i]},seed(case,0,k))
            raw=study.score(a,late,seed(case,1,k))
            add(f'canonical_full{k}',study.aggregate(raw))
            add(f'canonical_cheap{k}',study.aggregate(raw[:1]))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('vendor','historical','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--cases',type=int,nargs='+',required=True)
    args=p.parse_args()
    cache=Path.home()/'.cache/huggingface/hub'
    data=cache/'datasets--nvidia--ALOHA-Cosmos-Policy'/'snapshots'/DATA_REV
    out=args.out.resolve()
    assets=asset_manifest(args.vendor.resolve(),cache)
    panel=episode_panel(data,'pilot')
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sys.path.insert(0,str(args.historical.resolve()))
    from ensemble_aloha import EnsembleStudy
    import cv2
    cv2.setNumThreads(1)
    study=EnsembleStudy(assets)
    for case in args.cases:
        assert case in [4*t+n for t in range(5) for n in (0,1)]
        item=read_observation(panel[case],data)
        dest=out/f'exact{case:02}.npz'
        meta={k:item[k] for k in ('episode','position','frame','task')}
        meta.update(code=code,case=case)
        if dest.exists():
            with np.load(dest) as prev:assert meta==json.loads(str(prev['meta']))
            continue
        results,elapsed=study.timed(lambda:run(study,item,case))
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,meta=json.dumps(meta),**results)
        tmp.replace(dest)
        print('SAVED',case,round(elapsed,1),flush=True)

if __name__=='__main__':main()
