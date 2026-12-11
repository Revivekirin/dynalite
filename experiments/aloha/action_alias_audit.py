"""Does the future scorer distinguish action encodings that decode to the same command?"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from decision_audit import seed
from future_slots import DATA_REV, asset_manifest, clean_paths, episode_panel, read_observation


def factorial(study, item, case):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    torch = study.torch
    results={}
    acts=[study.action(item,195+i) for i in range(8)]
    results['actions']=np.asarray([a['actions'] for a in acts])
    idx=acts[0]['latent_indices']['action_latent_idx']
    assert idx==5
    index=torch.tensor([idx],device="cuda")
    source=acts[0]['generated_latent']
    assert all(torch.equal(source[:,:,:idx],a['generated_latent'][:,:,:idx]) for a in acts)
    def decode(x):
        return study.native.extract_action_chunk_from_latent_sequence(x,action_shape=(50,14),action_indices=index)
    def encode(x):
        return replace_latent_with_action_chunk(x.clone(),decode(x),index)
    zs=[a['generated_latent'] for a in acts]
    canonical=[encode(z) for z in zs]
    rest=[z[:,:,idx].double()-q[:,:,idx].double() for z,q in zip(zs,canonical)]
    # Rotating the pairing across episodes avoids relying on a particular adjacency of seeds.
    permutation=np.random.default_rng(990+case).permutation(8).reshape(-1,2)
    partner=np.empty(8,int)
    for i,j in permutation: partner[i]=j;partner[j]=i
    results['partner']=partner
    maxerr=0.
    def paired(a,fs,vs):
        early,_,late,_=clean_paths(study,a,fs)
        raw=study.score(a,late,vs)
        return np.array([study.aggregate(raw), study.aggregate(raw[:5]+study.score(a,early[1:],vs))])
    def collect(key,v):
        results.setdefault(key,[]).append(v)
    for i,(a,z,q) in enumerate(zip(acts,zs,canonical)):
        j=partner[i]
        w=q.clone()
        w[:,:,idx]=(w[:,:,idx].double()+rest[j]).to(w.dtype)
        collect('residual_rms',float(rest[i].square().mean().sqrt()))
        collect('swap_rms',float((rest[i]-rest[j]).square().mean().sqrt()))
        collect('command_pair_rms',float((q[:,:,idx]-canonical[j][:,:,idx]).square().mean().sqrt()))
        for lat in (w,q):
            err=float((decode(z)-decode(lat)).abs().max())
            maxerr=max(err,maxerr)
            assert err<2e-6,(err,z.dtype)
        for k in (1,2):
            fs,vs=seed(case,0,k),seed(case,1,k)
            if i==0:
                # Independent worker parity, also test that the rest of the
                # per-candidate data/latent context is immaterial.
                rehost=zs[1].clone()
                rehost[:,:,idx]=z[:,:,idx]
                results[f'parity{k}']=paired({**acts[1],'generated_latent':rehost},fs,vs)
            for name,lat in (('canonical',q),('swap',w)):
                collect(f'{name}{k}',paired({**a,'generated_latent':lat},fs,vs))
            # The action model generated an entire latent along with its action.
            # Zero planner-future calls, unchanged five-draw planning value head on that single latent.
            collect(f'parallel{k}',study.aggregate(study.score(a,[z],vs)))
        # Exact default seed convention, including overlaps across candidates and stages.
        # Sham keeps the seed convention but replaces candidate i with candidate 0
        # through the entire forecast and value stages.
        d=paired(a,195+i,195+i)
        collect('deployed',d)
        if i==0: blind=d[0]
        else:
            _,_,late,_=clean_paths(study,acts[0],195+i)
            blind=study.aggregate(study.score(acts[0],late,195+i))
        collect('deployed_blind',blind)
    results['max_decode_error']=maxerr
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('vendor','historical','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--cases',type=int,nargs='+',required=True)
    args=p.parse_args()
    cache=Path.home()/'.cache/huggingface/hub'
    data=cache/'datasets--nvidia--ALOHA-Cosmos-Policy'/'snapshots'/DATA_REV
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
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
        dest=out/f'alias{case:02}.npz'
        meta={k:item[k] for k in ('episode','position','frame','task')}
        meta.update(code=code,case=case)
        if dest.exists():
            with np.load(dest) as prev: assert meta==json.loads(str(prev['meta']))
            continue
        results,elapsed=study.timed(lambda:factorial(study,item,case))
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,meta=json.dumps(meta),**results)
        tmp.replace(dest)
        print('SAVED',case,round(elapsed,1),flush=True)

if __name__=='__main__':main()
